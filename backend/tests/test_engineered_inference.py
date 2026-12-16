import json
import pandas as pd
import pytest
from app.services.final_model_service import _engineered_test_features


@pytest.mark.parametrize('operation,expected',[
    ('add',35),('subtract',25),('difference',25),
    ('multiply',150),('product',150),('divide',6),('ratio',6),
])
def test_guided_arithmetic_is_recreated_for_predictions(tmp_path,operation,expected):
    source=tmp_path/'data.csv';pd.DataFrame({'a':[10,20,30],'b':[2,4,5]}).to_csv(source,index=False)
    split=tmp_path/'split.json';split.write_text(json.dumps({'train':[0,1],'test':[2]}))
    result=_engineered_test_features(
        {'validated_storage_path':str(source)},
        {'artifact_paths':{'split_row_ids':str(split)}},
        {'report':{'engineering':{'created':[{'name':'custom','transform':operation,'parents':['a','b']}]}}},
        pd.DataFrame({'a':[30],'b':[5]}),
    )
    assert result['custom'].iloc[0]==expected
