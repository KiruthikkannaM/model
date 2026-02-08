import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify


# ==================================================
# MODEL
# ==================================================
class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128, n_layers=2):
        super().__init__()

        layers = []
        in_dim = state_dim
        for _ in range(n_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            in_dim = hidden_dim

        self.shared = nn.Sequential(*layers)

        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),  # 128 → 64
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )

        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        features = self.shared(x)
        return self.actor(features), self.critic(features)

# ==================================================
# RECOMMENDER
# ==================================================

class FoodRecommender:
    def __init__(self, model_path, food_csv):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load menu / food DB
        self.food_df = pd.read_csv('/home/kiruthik-kanna-mahalingam/Desktop/Reinforcement/dataset/food_master.csv').reset_index(drop=True)
        # print("Hey!!")
        # print(self.food_df.columns.tolist())
        self.n_foods = len(self.food_df)

        # Load trained policy
        self.model = PolicyNet(state_dim=8, action_dim=self.n_foods).to(self.device)
        checkpoint = torch.load(
            "/home/kiruthik-kanna-mahalingam/Desktop/Reinforcement/src/checkpoints/best_model.pt",
            map_location=self.device,
            weights_only=False   # 🔑 THIS IS THE FIX
        )
        self.model.load_state_dict(checkpoint["network_state_dict"])
        self.model.eval()

    def preprocess_state(self, state):
        return np.array([
            state["health_score"] / 100,
            state["calories_today"] / 3000,
            state["protein_today"] / 150,
            state["sugar_today"] / 100,
            state["fat_today"] / 100,
            state["junk_count_7d"],
            state["calories_burned"],
            state["time_since_last_meal"] / 24
        ], dtype=np.float32)

    @torch.no_grad()
    def recommend(self, user_state, k=5):
        state = self.preprocess_state(user_state)
        state = torch.tensor(state).float().to(self.device)

        action_logits, value = self.model(state)
        probs = torch.softmax(action_logits, dim=-1).cpu().numpy()

        df = self.food_df.copy()
        df["score"] = probs

        top_k = df.sort_values("score", ascending=False).head(k)

        return top_k[[
            "food_name", "score", "health_score",
            "calories", "protein", "sugar", "fat"
        ]].to_dict(orient="records")


# ==================================================
# FLASK API
# ==================================================

app = Flask(__name__)

# Load recommender ONCE (important)
recommender = FoodRecommender(
    model_path="checkpoints/best_model.pt",
    food_csv="dataset/food_master.csv"
)


@app.route("/recommend", methods=["POST"])
def recommend():
    """
    POST /recommend
    JSON Body:
    {
        "health_score": 72,
        "calories_today": 1400,
        "protein_today": 55,
        "sugar_today": 40,
        "fat_today": 45,
        "junk_count_7d": 0.2,
        "calories_burned": 0.6,
        "time_since_last_meal": 3,
        "k": 5
    }
    """
    data = request.json

    try:
        k = data.get("k", 5)
        recommendations = recommender.recommend(data, k=k)

        return jsonify({
            "status": "success",
            "recommendations": recommendations
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400


if __name__ == "__main__":
    app.run(debug=True)
