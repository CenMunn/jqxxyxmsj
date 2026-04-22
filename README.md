# ML_Project

统一管理机器学习实验，支持以下任务：

1. 线性回归：房价预测
2. KNN：Titanic 二分类 + MNIST/CIFAR10 十分类
3. 逻辑回归：Titanic 二分类 + HOG 特征图像二分类
4. SVM：Titanic 二分类 + HOG 特征图像二分类

## 目录结构

```text
ML_Project/
├─data/
│  ├─titanic/
│  │  ├─train.csv
│  │  └─test.csv
│  ├─house/
│  │  └─house_data.csv
│  ├─mnist/
│  │  └─mnist_split.zip
│  └─cifar10/
│     └─cifar10_images.zip
├─src/
│  ├─data_preprocess.py
│  ├─KNN.py
│  ├─logistic_regression.py
│  ├─linear_regression.py
│  └─SVM.py
├─models/
│  └─results/
├─requirements.txt
├─README.md
└─main.py
```

## 安装依赖

```powershell
python -m pip install -r requirements.txt
```

## 统一调用方式

```powershell
python main.py --algo=<algo> --data=<data> --process=<process>
```

- `--algo`: `linear | knn | logistic | svm`
- `--data`: `house | titanic | mnist | cifar10`
- `--process`: `train | test | train_test`

## 示例命令

1. 线性回归做房价训练+测试

```powershell
python main.py --algo=linear --data=house --process=train_test --solver=gd --batch-size=32
```

2. KNN 做 Titanic 二分类

```powershell
python main.py --algo=knn --data=titanic --process=train_test --k=5
```

3. KNN 做 MNIST/CIFAR10 十分类

```powershell
python main.py --algo=knn --data=mnist --process=train_test --max-train=300 --max-test=100
python main.py --algo=knn --data=cifar10 --process=train_test --max-train=300 --max-test=100
```

4. 逻辑回归做 Titanic 二分类

```powershell
python main.py --algo=logistic --data=titanic --process=train_test --epochs=300 --batch-size=32
```

5. 逻辑回归基于 HOG 做图像二分类（指定两类）

```powershell
python main.py --algo=logistic --data=mnist --process=train_test --feature=hog --class-a=3 --class-b=8
python main.py --algo=logistic --data=cifar10 --process=train_test --feature=hog --class-a=cat --class-b=dog
```

6. SVM 做 Titanic 二分类与 HOG 图像二分类

```powershell
python main.py --algo=svm --data=titanic --process=train_test --c=2.0 --kernel=rbf
python main.py --algo=svm --data=mnist --process=train_test --feature=hog --class-a=3 --class-b=8
python main.py --algo=svm --data=cifar10 --process=train_test --feature=hog --class-a=cat --class-b=dog
```

## 模型与结果文件

- 模型保存路径：`models/算法_数据_日期.pkl`
- 指标日志：`models/results/accuracy.txt`
- 损失曲线图：`models/results/算法_数据_日期_loss.jpg`

例如：

- `models/logistic_mnist_20260416.pkl`
- `models/results/logistic_mnist_20260416_loss.jpg`
- `models/results/accuracy.txt`
