
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("canteen_shop_data.csv")

# Select numerical features
features = df[["Price", "Quantity", "Customer Satisfaction"]]

# Standardize data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

# Calculate WCSS for different K values
wcss = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(scaled_data)
    wcss.append(kmeans.inertia_)
    print(f"K={k}, WCSS={kmeans.inertia_:.2f}")

# Plot Elbow Graph
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker="o")

plt.title("Elbow Method for Optimal Number of Clusters")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.xticks(range(1, 11))
plt.grid(True)

plt.savefig("elbow_method.png", dpi=300)
plt.show()

print("Elbow Method completed!")
print("Graph saved as elbow_method.png")
