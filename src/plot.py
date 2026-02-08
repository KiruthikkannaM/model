import csv
import matplotlib.pyplot as plt

LOSS_LOG_FILE = "logs/ppo_loss.csv"

episodes = []
losses = []

with open(LOSS_LOG_FILE, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        episodes.append(int(row["episode"]))
        losses.append(float(row["loss"]))

plt.figure()
plt.plot(episodes, losses)
plt.xlabel("Episode")
plt.ylabel("PPO Loss")
plt.title("PPO Training Loss Curve")
plt.grid(True)
plt.savefig("loss_curve.png", dpi=200, bbox_inches="tight")
plt.close()

print("Saved plot to loss_curve.png")