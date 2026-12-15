import pandas as pd

def solution(df1, df2, df3):
    result_1 = pd.merge (df1, df2, on = "emp_id", how = "inner")
    result = pd.merge (result_1, df3, on = "emp_id", how = "left")
    return result