
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Load dataset
df = pd.read_csv("canteen_shop_data.csv")

# 2. Select numerical features
features = df[["Price", "Quantity", "Customer Satisfaction"]]

# 3. Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

# 4. Apply K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(scaled_data)

# 5. Display cluster information
print("\nCLUSTER RESULTS")
print(df.groupby("Cluster").agg(
    Transactions=("Item", "count"),
    Average_Price=("Price", "mean"),
    Average_Quantity=("Quantity", "mean"),
    Average_Satisfaction=("Customer Satisfaction", "mean"),
    Total_Sales=("Total", "sum")
).round(2))

# 6. Visualize clusters
plt.figure(figsize=(8, 5))

plt.scatter(
    df["Quantity"],
    df["Customer Satisfaction"],
    c=df["Cluster"],
    cmap="viridis",
    s=60
)

plt.xlabel("Quantity")
plt.ylabel("Customer Satisfaction")
plt.title("Canteen Transactions Using K-Means Clustering")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.tight_layout()
plt.show()

# 7. Save results
df.to_csv("canteen_clustered_results.csv", index=False)

print("\nAnalysis completed successfully!")
print("Results saved to canteen_clustered_results.csv")
