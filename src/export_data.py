from sklearn.datasets import load_iris
import pandas as pd

def main():
    data = load_iris(as_frame=True)
    df = data.frame
    df.to_csv("data/raw/iris.csv", index=False)

if __name__ == "__main__":
    main()
