import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# ============================================================================
# TimesNet Implementation for Point-wise Anomaly Detection
# ============================================================================

class Inception_Block_V1(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=6, init_weight=True):
        super(Inception_Block_V1, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_kernels = num_kernels
        kernels = []
        for i in range(self.num_kernels):
            kernels.append(nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i))
        self.kernels = nn.ModuleList(kernels)
        if init_weight:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        res_list = []
        for i in range(self.num_kernels):
            res_list.append(self.kernels[i](x))
        res = torch.stack(res_list, dim=-1).mean(-1)
        return res


def FFT_for_Period(x, k=2):
    xf = torch.fft.rfft(x, dim=1)
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    return period, abs(xf).mean(-1)[:, top_list]


class TimesBlock(nn.Module):
    def __init__(self, seq_len, pred_len, top_k, d_model, d_ff, num_kernels):
        super(TimesBlock, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.k = top_k
        self.conv = nn.Sequential(
            Inception_Block_V1(d_model, d_ff, num_kernels=num_kernels),
            nn.GELU(),
            Inception_Block_V1(d_ff, d_model, num_kernels=num_kernels)
        )

    def forward(self, x):
        B, T, N = x.size()
        period_list, period_weight = FFT_for_Period(x, self.k)

        res = []
        for i in range(self.k):
            period = period_list[i]
            if (self.seq_len + self.pred_len) % period != 0:
                length = (((self.seq_len + self.pred_len) // period) + 1) * period
                padding = torch.zeros([x.shape[0], (length - (self.seq_len + self.pred_len)), x.shape[2]]).to(x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = (self.seq_len + self.pred_len)
                out = x
            out = out.reshape(B, length // period, period, N).permute(0, 3, 1, 2).contiguous()
            out = self.conv(out)
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            res.append(out[:, :(self.seq_len + self.pred_len), :])
        res = torch.stack(res, dim=-1)
        period_weight = F.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(1).unsqueeze(1).repeat(1, T, N, 1)
        res = torch.sum(res * period_weight, -1)
        res = res + x
        return res


class TimesNetPointwiseAnomalyDetector(nn.Module):
    """
    TimesNet for Point-wise Anomaly Detection.
    Returns reconstruction error at each time step to identify
    exactly when and where anomalies occur.
    """
    def __init__(self, seq_len, top_k=5, d_model=64, d_ff=64, 
                 num_kernels=6, e_layers=2, enc_in=1):
        super(TimesNetPointwiseAnomalyDetector, self).__init__()
        self.seq_len = seq_len
        self.enc_in = enc_in
        
        # Encoder
        self.enc_embedding = nn.Linear(enc_in, d_model)
        
        # TimesNet blocks
        self.encoder = nn.ModuleList([
            TimesBlock(seq_len, 0, top_k, d_model, d_ff, num_kernels)
            for _ in range(e_layers)
        ])
        self.encoder_norm = nn.LayerNorm(d_model)
        
        # Decoder (reconstruction)
        self.decoder = nn.Linear(d_model, enc_in)

    def forward(self, x):
        # Encode
        enc_out = self.enc_embedding(x)
        
        for layer in self.encoder:
            enc_out = layer(enc_out)
        
        enc_out = self.encoder_norm(enc_out)
        
        # Decode (reconstruct)
        reconstruction = self.decoder(enc_out)
        
        return reconstruction
    
    def get_pointwise_anomaly_score(self, x):
        """
        Calculate anomaly score at each time step.
        Returns: [Batch, Time] - anomaly score for each time point
        """
        reconstruction = self.forward(x)
        # MSE per time step per channel, averaged over channels
        score = torch.mean((x - reconstruction) ** 2, dim=2)  # [Batch, Time]
        return score
    
    def get_sequence_anomaly_score(self, x):
        """
        Calculate overall anomaly score for the entire sequence.
        """
        pointwise_scores = self.get_pointwise_anomaly_score(x)
        return torch.mean(pointwise_scores, dim=1)  # [Batch]


class AnomalySegmentDetector:
    """
    Detects continuous anomaly segments and returns their start/end times.
    """
    def __init__(self, threshold, min_anomaly_length=5, merge_gap=10):
        """
        Args:
            threshold: Anomaly score threshold
            min_anomaly_length: Minimum length (in samples) to consider as anomaly
            merge_gap: Merge anomaly segments if gap is smaller than this
        """
        self.threshold = threshold
        self.min_anomaly_length = min_anomaly_length
        self.merge_gap = merge_gap
    
    def detect_segments(self, anomaly_scores, sampling_rate=40):
        """
        Detect anomaly segments from point-wise scores.
        
        Args:
            anomaly_scores: [Time] array of anomaly scores
            sampling_rate: Hz
            
        Returns:
            List of dicts with 'start_time', 'end_time', 'start_idx', 'end_idx', 'max_score'
        """
        # Binary mask: 1 where anomaly, 0 where normal
        is_anomaly = (anomaly_scores > self.threshold).astype(int)
        
        # Find segments
        segments = []
        in_anomaly = False
        start_idx = 0
        
        for i in range(len(is_anomaly)):
            if is_anomaly[i] == 1 and not in_anomaly:
                # Start of anomaly
                start_idx = i
                in_anomaly = True
            elif is_anomaly[i] == 0 and in_anomaly:
                # End of anomaly
                end_idx = i - 1
                if end_idx - start_idx + 1 >= self.min_anomaly_length:
                    segments.append({
                        'start_idx': start_idx,
                        'end_idx': end_idx,
                        'max_score': np.max(anomaly_scores[start_idx:end_idx+1])
                    })
                in_anomaly = False
        
        # Handle case where sequence ends during anomaly
        if in_anomaly:
            end_idx = len(is_anomaly) - 1
            if end_idx - start_idx + 1 >= self.min_anomaly_length:
                segments.append({
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                    'max_score': np.max(anomaly_scores[start_idx:end_idx+1])
                })
        
        # Merge nearby segments
        segments = self._merge_segments(segments)
        
        # Convert indices to time
        for seg in segments:
            seg['start_time'] = seg['start_idx'] / sampling_rate
            seg['end_time'] = seg['end_idx'] / sampling_rate
            seg['duration'] = seg['end_time'] - seg['start_time']
        
        return segments
    
    def _merge_segments(self, segments):
        """Merge segments that are close together"""
        if len(segments) <= 1:
            return segments
        
        merged = []
        current = segments[0].copy()
        
        for seg in segments[1:]:
            if seg['start_idx'] - current['end_idx'] <= self.merge_gap:
                # Merge
                current['end_idx'] = seg['end_idx']
                current['max_score'] = max(current['max_score'], seg['max_score'])
            else:
                merged.append(current)
                current = seg.copy()
        
        merged.append(current)
        return merged


# ============================================================================
# Seismic Dataset with Point-wise Anomaly Labels
# ============================================================================

class SeismicPointwiseDataset(Dataset):
    def __init__(self, num_samples=1000, seq_len=512, sampling_rate=40, 
                 anomaly_ratio=0.1, mode='train'):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.sampling_rate = sampling_rate
        self.mode = mode
        self.anomaly_ratio = anomaly_ratio if mode == 'test' else 0.0
        self.data, self.labels, self.pointwise_labels = self._generate_data()
    
    def _generate_data(self):
        data = []
        labels = []
        pointwise_labels = []
        
        num_anomalies = int(self.num_samples * self.anomaly_ratio)
        num_normal = self.num_samples - num_anomalies
        
        # Normal samples
        for _ in range(num_normal):
            signal = self._generate_normal()
            data.append(signal)
            labels.append(0)
            pointwise_labels.append(np.zeros(self.seq_len, dtype=np.int64))
        
        # Anomalous samples
        for _ in range(num_anomalies):
            signal, pw_labels = self._generate_anomaly_with_labels()
            data.append(signal)
            labels.append(1)
            pointwise_labels.append(pw_labels)
        
        # Shuffle
        indices = np.random.permutation(self.num_samples)
        data = np.array(data, dtype=np.float32)[indices]
        labels = np.array(labels, dtype=np.int64)[indices]
        pointwise_labels = np.array(pointwise_labels, dtype=np.int64)[indices]
        
        return data, labels, pointwise_labels
    
    def _generate_normal(self):
        t = np.linspace(0, self.seq_len / self.sampling_rate, self.seq_len)
        signal = 0.1 * np.random.randn(self.seq_len)
        
        for freq in [0.5, 1.0, 2.0]:
            signal += 0.05 * np.sin(2 * np.pi * freq * t + np.random.rand() * 2 * np.pi)
        
        signal += 0.02 * np.random.randn(self.seq_len)
        return signal.reshape(-1, 1)
    
    def _generate_anomaly_with_labels(self):
        """Generate anomaly and return point-wise labels"""
        signal = self._generate_normal().flatten()
        pw_labels = np.zeros(self.seq_len, dtype=np.int64)
        
        # Add 1-3 anomalous segments
        num_segments = np.random.randint(1, 4)
        
        for _ in range(num_segments):
            # Random position and length
            spike_pos = np.random.randint(50, self.seq_len - 100)
            spike_width = np.random.randint(20, 60)
            spike_amplitude = np.random.uniform(0.8, 2.0)
            
            # Create spike
            t_spike = np.arange(spike_width)
            spike = spike_amplitude * np.exp(-t_spike / 8) * np.sin(2 * np.pi * 5 * t_spike / self.sampling_rate)
            
            end_pos = min(spike_pos + spike_width, self.seq_len)
            signal[spike_pos:end_pos] += spike[:end_pos - spike_pos]
            
            # Mark as anomaly in labels
            pw_labels[spike_pos:end_pos] = 1
        
        return signal.reshape(-1, 1), pw_labels
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return (torch.from_numpy(self.data[idx]), 
                self.labels[idx], 
                torch.from_numpy(self.pointwise_labels[idx]))


# ============================================================================
# Training and Evaluation
# ============================================================================

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    
    for batch_x, _, _ in dataloader:
        batch_x = batch_x.to(device)
        
        optimizer.zero_grad()
        reconstruction = model(batch_x)
        loss = F.mse_loss(reconstruction, batch_x)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate_pointwise_detection(model, dataloader, device, threshold=None):
    """Evaluate point-wise anomaly detection"""
    model.eval()
    all_scores = []
    all_pw_labels = []
    
    with torch.no_grad():
        for batch_x, _, batch_pw_labels in dataloader:
            batch_x = batch_x.to(device)
            scores = model.get_pointwise_anomaly_score(batch_x)
            
            all_scores.append(scores.cpu().numpy())
            all_pw_labels.append(batch_pw_labels.numpy())
    
    all_scores = np.concatenate(all_scores, axis=0)  # [N, Time]
    all_pw_labels = np.concatenate(all_pw_labels, axis=0)  # [N, Time]
    
    # Flatten for point-wise metrics
    scores_flat = all_scores.flatten()
    labels_flat = all_pw_labels.flatten()
    
    # Determine threshold
    if threshold is None:
        threshold = np.percentile(scores_flat[labels_flat == 0], 99)
    
    # Predictions
    predictions = (scores_flat > threshold).astype(int)
    
    # Metrics
    tp = np.sum((predictions == 1) & (labels_flat == 1))
    fp = np.sum((predictions == 1) & (labels_flat == 0))
    tn = np.sum((predictions == 0) & (labels_flat == 0))
    fn = np.sum((predictions == 0) & (labels_flat == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'threshold': threshold,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'all_scores': all_scores,
        'all_pw_labels': all_pw_labels
    }


def visualize_pointwise_detection(model, dataset, device, threshold, sampling_rate=40):
    """Visualize point-wise anomaly detection with start/end times"""
    model.eval()
    detector = AnomalySegmentDetector(threshold, min_anomaly_length=5, merge_gap=10)
    
    # Find a sample with anomalies
    anomaly_indices = np.where(dataset.labels == 1)[0]
    if len(anomaly_indices) == 0:
        print("No anomalies in dataset")
        return
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))
    
    idx = anomaly_indices[0]
    signal, label, pw_labels = dataset[idx]
    signal_tensor = signal.unsqueeze(0).to(device)
    
    with torch.no_grad():
        reconstruction = model(signal_tensor)
        scores = model.get_pointwise_anomaly_score(signal_tensor)
    
    signal_np = signal.squeeze().numpy()
    reconstruction_np = reconstruction.squeeze().cpu().numpy()
    scores_np = scores.squeeze().cpu().numpy()
    pw_labels_np = pw_labels.numpy()
    
    time_axis = np.arange(len(signal_np)) / sampling_rate
    
    # Detect segments
    segments = detector.detect_segments(scores_np, sampling_rate)
    
    # Plot 1: Original signal with true anomaly regions
    axes[0].plot(time_axis, signal_np, 'b-', alpha=0.7, label='Signal')
    anomaly_regions = pw_labels_np == 1
    if np.any(anomaly_regions):
        axes[0].fill_between(time_axis, signal_np.min(), signal_np.max(), 
                             where=anomaly_regions, alpha=0.3, color='red', label='True Anomaly')
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title('Original Signal with True Anomaly Regions')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot 2: Reconstruction
    axes[1].plot(time_axis, signal_np, 'b-', alpha=0.5, label='Original')
    axes[1].plot(time_axis, reconstruction_np, 'r-', alpha=0.7, label='Reconstructed')
    axes[1].set_ylabel('Amplitude')
    axes[1].set_title('Reconstruction')
    axes[1].legend()
    axes[1].grid(True)
    
    # Plot 3: Anomaly scores with detected segments
    axes[2].plot(time_axis, scores_np, 'g-', label='Anomaly Score')
    axes[2].axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold:.4f})')
    
    # Highlight detected segments
    for i, seg in enumerate(segments):
        axes[2].axvspan(seg['start_time'], seg['end_time'], alpha=0.3, color='red')
        axes[2].text(seg['start_time'], axes[2].get_ylim()[1] * 0.9, 
                    f"A{i+1}", fontsize=10, fontweight='bold')
    
    axes[2].set_xlabel('Time (seconds)')
    axes[2].set_ylabel('Score')
    axes[2].set_title('Point-wise Anomaly Scores and Detected Segments')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig('pointwise_anomaly_detection.png', dpi=150)
    
    # Print detected segments
    print("\n" + "="*70)
    print("DETECTED ANOMALY SEGMENTS:")
    print("="*70)
    if segments:
        for i, seg in enumerate(segments):
            print(f"Anomaly {i+1}:")
            print(f"  Start Time: {seg['start_time']:.3f} seconds (sample {seg['start_idx']})")
            print(f"  End Time:   {seg['end_time']:.3f} seconds (sample {seg['end_idx']})")
            print(f"  Duration:   {seg['duration']:.3f} seconds")
            print(f"  Max Score:  {seg['max_score']:.6f}")
            print()
    else:
        print("No anomalies detected in this sample")
    print("="*70)
    
    print("\nVisualization saved as 'pointwise_anomaly_detection.png'")


# ============================================================================
# Main Script
# ============================================================================

def main():
    # Hyperparameters
    seq_len = 512
    batch_size = 32
    num_epochs = 30
    learning_rate = 0.001
    sampling_rate = 40
    
    # Model parameters
    top_k = 3
    d_model = 64
    d_ff = 128
    num_kernels = 6
    e_layers = 2
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Generate datasets
    print("\nGenerating datasets with point-wise labels...")
    train_dataset = SeismicPointwiseDataset(
        num_samples=800, seq_len=seq_len, sampling_rate=sampling_rate, mode='train'
    )
    test_dataset = SeismicPointwiseDataset(
        num_samples=200, seq_len=seq_len, sampling_rate=sampling_rate, 
        anomaly_ratio=0.15, mode='test'
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Training: {len(train_dataset)} samples (all normal)")
    print(f"Testing: {len(test_dataset)} samples ({np.sum(test_dataset.labels == 0)} normal, "
          f"{np.sum(test_dataset.labels == 1)} with anomalies)")
    
    # Initialize model
    print("\nInitializing TimesNet Point-wise Anomaly Detector...")
    model = TimesNetPointwiseAnomalyDetector(
        seq_len=seq_len, top_k=top_k, d_model=d_model, d_ff=d_ff,
        num_kernels=num_kernels, e_layers=e_layers, enc_in=1
    ).to(device)
    
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training
    print("\nTraining...")
    print("-" * 70)
    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {train_loss:.6f}")
    print("-" * 70)
    
    # Determine threshold
    print("\nDetermining threshold...")
    train_results = evaluate_pointwise_detection(model, train_loader, device)
    threshold = train_results['threshold']
    print(f"Threshold (99th percentile): {threshold:.6f}")
    
    # Evaluate
    print("\nEvaluating point-wise detection...")
    test_results = evaluate_pointwise_detection(model, test_loader, device, threshold)
    print(f"\nPoint-wise Metrics:")
    print(f"  Precision: {test_results['precision']:.4f}")
    print(f"  Recall:    {test_results['recall']:.4f}")
    print(f"  F1-Score:  {test_results['f1']:.4f}")
    
    # Visualize
    visualize_pointwise_detection(model, test_dataset, device, threshold, sampling_rate)
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'threshold': threshold,
        'config': {
            'seq_len': seq_len, 'top_k': top_k, 'd_model': d_model,
            'd_ff': d_ff, 'num_kernels': num_kernels, 'e_layers': e_layers
        }
    }, 'timesnet_pointwise_detector.pth')
    print("\nModel saved as 'timesnet_pointwise_detector.pth'")


if __name__ == "__main__":
    main()
