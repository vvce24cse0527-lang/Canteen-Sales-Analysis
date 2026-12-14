
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("canteen_shop_data.csv")

# Sales by food item
item_sales = df.groupby("Item")["Total"].sum().sort_values(ascending=False)

# Quantity sold by food item
item_quantity = df.groupby("Item")["Quantity"].sum().sort_values(ascending=False)

# Transactions by payment method
payment_counts = df["Payment Method"].value_counts()

# Customer satisfaction by food item
satisfaction = df.groupby("Item")["Customer Satisfaction"].mean()

# Display results
print("\nSALES BY FOOD ITEM")
print(item_sales)

print("\nQUANTITY SOLD")
print(item_quantity)

print("\nPAYMENT METHOD USAGE")
print(payment_counts)

print("\nAVERAGE CUSTOMER SATISFACTION")
print(satisfaction.round(2))

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

item_sales.plot(kind="bar", ax=axes[0, 0], title="Sales by Food Item")
axes[0, 0].set_ylabel("Total Sales")

item_quantity.plot(kind="bar", ax=axes[0, 1], title="Quantity Sold by Food Item")
axes[0, 1].set_ylabel("Quantity")

payment_counts.plot(kind="pie", autopct="%1.1f%%", ax=axes[1, 0],
                    title="Payment Method Distribution")
axes[1, 0].set_ylabel("")

satisfaction.plot(kind="bar", ax=axes[1, 1],
                  title="Customer Satisfaction by Food Item")
axes[1, 1].set_ylabel("Average Satisfaction")

plt.tight_layout()
plt.savefig("sales_analysis.png", dpi=300)
plt.show()

print("\nSales analysis completed!")
print("Graph saved as sales_analysis.png")
