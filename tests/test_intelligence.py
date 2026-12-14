import pandas as pd
from modules.intelligence import impact, risk, compare_strategies, capture_schema, schema_drift
from modules.cleaner import handle_missing

def test_simulation():
    df=pd.DataFrame({'age':['20','30',None]})
    original=df.copy()
    result=compare_strategies(df,'age')
    assert result.set_index('strategy').loc['median','mean_after']==25
    assert result.set_index('strategy').loc['drop_rows','retention']==2/3
    pd.testing.assert_frame_equal(df,original)

def test_risk():
    df=pd.DataFrame({'age':['20',None]})
    assert risk(handle_missing(df,['age'],'drop_rows'),df,{})[0]=='High'
    assert risk(handle_missing(df,['age'],'median'),df,{})[0]=='Medium'

def test_drift():
    df=pd.DataFrame({'age':['20','30']})
    assert schema_drift(capture_schema(df),df).empty
    assert set(schema_drift(capture_schema(df),df.rename(columns={'age':'ages'})).issue)=={'Missing column','Additional column'}
