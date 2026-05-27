import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()
x= iris.data
y= iris.target

data_positions = iris.target  # 데이터 위치(인덱스)를 나타내는 배열 (0, 1, 2)
plt.figure(figsize=(10, 6))

X_train, X_test, y_train, y_test = train_test_split(x,y,test_size=0.2)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
fig, (ax1, ax2,ax3) = plt.subplots(1, 3, figsize=(14, 6))

accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

x_index =2 
y_index =3


# [그래프 1] 전체 데이터 분포 (150개 전체를 보라, 초록, 노란색으로 표현)
# cmap='viridis'는 순서대로 보라색, 초록색, 노란색 계열을 나타냅니다.
scatter1 = ax1.scatter(
    x[:, x_index],
    x[:, y_index],
    c=y,
    cmap="viridis",
    s=100,
    edgecolors="k",
    alpha=0.8,
)
ax1.set_title("All 150 Data (Purple/Green/Yellow)", fontsize=13)
ax1.set_xlabel(iris.feature_names[x_index])
ax1.set_ylabel(iris.feature_names[y_index])
ax1.grid(True, linestyle="--", alpha=0.5)

# [그래프 2] 실제 정답 분포 (테스트 데이터 30개)
scatter2 = ax2.scatter(
    X_test[:, x_index],
    X_test[:, y_index],
    c=y_test,
    cmap="viridis",
    s=100,
    edgecolors="k",
)
ax2.set_title("Actual Varieties (y_test)", fontsize=13)
ax2.set_xlabel(iris.feature_names[x_index])
ax2.set_ylabel(iris.feature_names[y_index])
ax2.grid(True, linestyle="--", alpha=0.5)

# [그래프 3] AI의 예측 분포 (테스트 데이터 30개)
scatter3 = ax3.scatter(
    X_test[:, x_index],
    X_test[:, y_index],
    c=y_pred,
    cmap="viridis",
    s=100,
    edgecolors="k",
)
ax3.set_title("AI Predicted Varieties (y_pred)", fontsize=13)
ax3.set_xlabel(iris.feature_names[x_index])
ax3.set_ylabel(iris.feature_names[y_index])
ax3.grid(True, linestyle="--", alpha=0.5)

# 첫 번째 그래프에 꽃 이름을 알려주는 범례 추가
legend = ax1.legend(
    *scatter1.legend_elements(), title="Species", loc="lower right"
)
for i, text in enumerate(iris.target_names):
    legend.get_texts()[i].set_text(text)

# 그래프 화면 표시
plt.tight_layout()
plt.show()