import pandas as pd

data = pd.read_csv("Mall_Customers.csv")

print(data.head())
import seaborn as sns
import matplotlib.pyplot as plt

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    data=data
)

plt.show()


from sklearn.cluster import KMeans

X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

kmeans = KMeans(n_clusters=5)

data['Cluster'] = kmeans.fit_predict(X)

print(data.head())


sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set1',
    data=data
)

plt.show()
