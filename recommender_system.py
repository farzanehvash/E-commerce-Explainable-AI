import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot://matplotlib.pyplot as plt
import numpy as np

# 1. ساخت یک دیتاست فرضی برای نمایش خروجی واقعی
def create_dummy_data(num_users=100, num_items=50, num_interactions=500):
    user_indices = np.random.randint(0, num_users, num_interactions)
    item_indices = np.random.randint(0, num_items, num_interactions)
    ratings = np.random.uniform(1, 5, num_interactions)
    return torch.LongTensor(user_indices), torch.LongTensor(item_indices), torch.FloatTensor(ratings)

# 2. معماری مدل (NCF + Attention)
class NCFAttentionModel(nn.Module):
    def __init__(self, num_users, num_items, embed_size=32):
        super(NCFAttentionModel, self).__init__()
        self.user_embed = nn.Embedding(num_users, embed_size)
        self.item_embed = nn.Embedding(num_items, embed_size)
        
        # لایه Attention برای تفسیرپذیری
        self.attention = nn.Sequential(
            nn.Linear(embed_size * 2, 1),
            nn.Softmax(dim=1)
        )
        
        self.fc_layers = nn.Sequential(
            nn.Linear(embed_size * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, user_indices, item_indices):
        user_vec = self.user_embed(user_indices)
        item_vec = self.item_embed(item_indices)
        combined = torch.cat([user_vec, item_vec], dim=-1)
        
        # اعمال Attention
        attn_weights = self.attention(combined)
        context = combined * attn_weights
        
        prediction = self.fc_layers(context)
        return prediction, attn_weights

# 3. فرآیند آموزش و تولید خروجی
def train_model():
    # پارامترها
    num_users, num_items = 100, 50
    model = NCFAttentionModel(num_users, num_items)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # ایجاد داده‌های فرضی
    users, items, ratings = create_dummy_data(num_users, num_items)

    epochs = 50
    loss_history = []

    print("Starting Training...")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        predictions, _ = model(users, items)
        loss = criterion(predictions.squeeze(), ratings)
        
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

    print("\nTraining Complete!")
    
    # 4. رسم نمودار خروجی (بسیار مهم برای استاد)
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, label='Training Loss', color='red')
    plt.title('Model Convergence (Loss Curve)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show() # این خط باعث می‌شود نمودار نمایش داده شود

if __name__ == "__main__":
    train_model()
