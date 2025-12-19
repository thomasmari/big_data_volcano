import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# ============================================================================
# TimesNet Implementation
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


class TimesNet(nn.Module):
    def __init__(self, seq_len, pred_len=0, top_k=5, d_model=64, d_ff=64, 
                 num_kernels=6, e_layers=2, enc_in=1, num_classes=2):
        super(TimesNet, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.model_type = 'classification'
        self.enc_in = enc_in
        
        # Embedding
        self.enc_embedding = nn.Linear(enc_in, d_model)
        
        # TimesNet blocks
        self.model = nn.ModuleList([
            TimesBlock(seq_len, pred_len, top_k, d_model, d_ff, num_kernels)
            for _ in range(e_layers)
        ])
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Classification head
        self.projection = nn.Linear(d_model * seq_len, num_classes)

    def forward(self, x):
        # x: [Batch, Time, Channel]
        enc_out = self.enc_embedding(x)
        
        for layer in self.model:
            enc_out = layer(enc_out)
        
        enc_out = self.layer_norm(enc_out)
        
        # Classification
        output = enc_out.reshape(enc_out.shape[0], -1)
        output = self.projection(output)
        return output


# ============================================================================
# Dummy Seismic Dataset Generator
# ============================================================================

class SeismicDataset(Dataset):
    def __init__(self, num_samples=1000, seq_len=512, sampling_rate=40):
        """
        Generate synthetic seismic data with 2 classes:
        - Class 0: Normal seismic activity (low amplitude noise)
        - Class 1: Anomalous seismic activity (spikes/tremors)
        
        Args:
            num_samples: Number of samples to generate
            seq_len: Length of each time series (samples)
            sampling_rate: Sampling rate in Hz
        """
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.sampling_rate = sampling_rate
        self.data, self.labels = self._generate_data()
    
    def _generate_data(self):
        data = []
        labels = []
        
        for i in range(self.num_samples):
            if i % 2 == 0:  # Normal seismic activity
                signal = self._generate_normal()
                label = 0
            else:  # Anomalous activity
                signal = self._generate_anomaly()
                label = 1
            
            data.append(signal)
            labels.append(label)
        
        data = np.array(data, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        
        return data, labels
    
    def _generate_normal(self):
        """Generate normal seismic background noise"""
        # Low frequency background noise
        t = np.linspace(0, self.seq_len / self.sampling_rate, self.seq_len)
        signal = 0.1 * np.random.randn(self.seq_len)
        
        # Add some low frequency components
        for freq in [0.5, 1.0, 2.0]:
            signal += 0.05 * np.sin(2 * np.pi * freq * t + np.random.rand() * 2 * np.pi)
        
        return signal.reshape(-1, 1)
    
    def _generate_anomaly(self):
        """Generate anomalous seismic activity with spikes"""
        signal = self._generate_normal().flatten()
        
        # Add random spikes/tremors
        num_spikes = np.random.randint(2, 5)
        for _ in range(num_spikes):
            spike_pos = np.random.randint(50, self.seq_len - 50)
            spike_width = np.random.randint(10, 30)
            spike_amplitude = np.random.uniform(0.5, 1.5)
            
            # Create spike with exponential decay
            t_spike = np.arange(spike_width)
            spike = spike_amplitude * np.exp(-t_spike / 5) * np.sin(2 * np.pi * 5 * t_spike / self.sampling_rate)
            
            end_pos = min(spike_pos + spike_width, self.seq_len)
            signal[spike_pos:end_pos] += spike[:end_pos - spike_pos]
        
        return signal.reshape(-1, 1)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx]), self.labels[idx]


# ============================================================================
# Training Script
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def visualize_samples(dataset, num_samples=4):
    """Visualize sample seismic signals"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for i in range(num_samples):
        signal, label = dataset[i]
        axes[i].plot(signal.numpy())
        axes[i].set_title(f'Class {label} - {"Anomaly" if label == 1 else "Normal"}')
        axes[i].set_xlabel('Sample')
        axes[i].set_ylabel('Amplitude')
        axes[i].grid(True)
    
    plt.tight_layout()
    plt.savefig('seismic_samples.png')
    print("Sample visualization saved as 'seismic_samples.png'")


def main():
    # Hyperparameters
    seq_len = 512  # 512 samples at 40Hz = 12.8 seconds
    batch_size = 32
    num_epochs = 20
    learning_rate = 0.001
    
    # Model parameters
    top_k = 3
    d_model = 64
    d_ff = 128
    num_kernels = 6
    e_layers = 2
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Generate datasets
    print("Generating seismic datasets...")
    train_dataset = SeismicDataset(num_samples=800, seq_len=seq_len, sampling_rate=40)
    test_dataset = SeismicDataset(num_samples=200, seq_len=seq_len, sampling_rate=40)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Visualize samples
    visualize_samples(train_dataset)
    
    # Initialize model
    print("\nInitializing TimesNet model...")
    model = TimesNet(
        seq_len=seq_len,
        pred_len=0,
        top_k=top_k,
        d_model=d_model,
        d_ff=d_ff,
        num_kernels=num_kernels,
        e_layers=e_layers,
        enc_in=1,
        num_classes=2
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    print("\nStarting training...")
    print("-" * 70)
    
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
    
    print("-" * 70)
    print("Training completed!")
    
    # Save model
    torch.save(model.state_dict(), 'timesnet_seismic.pth')
    print("\nModel saved as 'timesnet_seismic.pth'")
    
    # Test on a few samples
    print("\nTesting on sample predictions...")
    model.eval()
    with torch.no_grad():
        for i in range(5):
            signal, label = test_dataset[i]
            signal = signal.unsqueeze(0).to(device)
            output = model(signal)
            _, predicted = torch.max(output.data, 1)
            print(f"Sample {i+1}: True Label = {label}, Predicted = {predicted.item()}")


if __name__ == "__main__":
    main()
