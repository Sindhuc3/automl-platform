"""Account/API integration tests using isolated in-memory collections only."""
import io
import sys
from unittest.mock import Mock

import pytest

mongomock = pytest.importorskip('mongomock')
pytest.importorskip('fastapi')
from fastapi.testclient import TestClient
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

from app.main import app
from app.database import mongodb as db
from app.services import dataset_service, run_service
from app.auth import service, security


@pytest.fixture
def api(monkeypatch, tmp_path):
    client = mongomock.MongoClient()
    database = client['isolated_accounts']
    # Replace every imported collection reference, including route/service aliases.
    for name, module in list(sys.modules.items()):
        if name.startswith('app.') and module is not None:
            for attr, value in list(vars(module).items()):
                if isinstance(value, Collection):
                    monkeypatch.setattr(module, attr, database[value.name])
    monkeypatch.setattr(db, 'client', client)
    monkeypatch.setattr(db, 'database', database)
    monkeypatch.setattr(dataset_service, 'DATASETS_PATH', tmp_path)
    monkeypatch.setattr(run_service, '_EXECUTOR', Mock())
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c, database


def register(c, email='sin@example.test', guest=None):
    headers={'X-Guest-Id':guest} if guest else {}
    return c.post('/api/auth/register', json={
        'name':'Sin', 'email':email, 'password':'correct-password', 'guest_id':guest,
    }, headers=headers)


def upload(c, headers):
    return c.post('/api/datasets/upload', headers=headers,
                  files={'file':('sample.csv', b'age,score,outcome\n21,10,0\n22,12,1\n23,15,0\n', 'text/csv')})


def test_signup_login_me_and_no_password_leak(api):
    c,database=api
    r=register(c, ' SIN@Example.Test ')
    assert r.status_code==200, r.text
    data=r.json(); assert data['user']['email']=='sin@example.test'
    assert set(data['user'])=={'user_id','name','email'}
    stored=database.users.find_one({'email':'sin@example.test'})
    assert stored['password_hash']!='correct-password'
    assert security.verify_password('correct-password',stored['password_hash'])
    h={'Authorization':'Bearer '+data['token']}
    assert c.get('/api/auth/me',headers=h).json()['authenticated'] is True
    assert c.get('/api/auth/me').json()['authenticated'] is False
    login=c.post('/api/auth/login',json={'email':'SIN@EXAMPLE.TEST','password':'correct-password'})
    assert login.status_code==200
    assert login.json()['user']==data['user']
    assert 'password' not in login.text


@pytest.mark.parametrize('payload', [
    {}, {'email':'invalid','password':'password123'},
    {'email':'valid@example.test','password':'short'},
    {'email':42,'password':'password123'},
    {'email':['a@b.test'],'password':'password123'},
    {'email':'a@b.test','password':123456789},
    {'email':'a@b.test','password':['password123']},
    {'name':{},'email':'a@b.test','password':'password123'},
])
def test_invalid_registration_is_client_error(api,payload):
    c,d=api
    r=c.post('/api/auth/register',json=payload)
    assert 400<=r.status_code<500, r.text
    assert d.users.count_documents({})==0


def test_duplicate_email_case_insensitive(api):
    c,d=api
    assert register(c).status_code==200
    assert register(c,'SIN@example.test').status_code==400
    assert d.users.count_documents({})==1


def test_duplicate_email_race_is_client_error(api,monkeypatch):
    c,d=api
    def duplicate(*args,**kwargs): raise DuplicateKeyError('simulated concurrent email registration')
    monkeypatch.setattr(service.users_collection,'insert_one',duplicate)
    r=register(c)
    assert r.status_code==400, r.text


@pytest.mark.parametrize('payload',[
    {}, {'email':'missing@example.test','password':'password123'},
    {'email':'sin@example.test','password':'wrong-password'},
    {'email':42,'password':'password123'},
    {'email':'sin@example.test','password':{}},
])
def test_invalid_login_does_not_crash(api,payload):
    c,d=api
    register(c)
    r=c.post('/api/auth/login',json=payload)
    assert 400<=r.status_code<500, r.text


def test_guest_adoption_and_two_account_isolation(api):
    c,d=api
    guest={'X-Guest-Id':'guest_session_123'}
    up=upload(c,guest); assert up.status_code==200,up.text
    did=up.json()['dataset_id']
    d.automl_runs.insert_one({'run_id':'guest-run','dataset_id':did,'owner':'guest:guest_session_123','mode':'automatic','status':'completed','created_at':'2026-11-02'})
    first=register(c,guest='guest_session_123').json()
    assert first['claimed_items']==2
    h1={'Authorization':'Bearer '+first['token']}
    second=register(c,'second@example.test').json()
    h2={'Authorization':'Bearer '+second['token']}
    assert len(c.get('/api/datasets',headers=h1).json()['datasets'])==1
    assert c.get('/api/datasets',headers=h2).json()['datasets']==[]
    assert c.get('/api/runs',headers=h2).json()['runs']==[]
    for h in [h2,guest,{}]:
        assert c.get(f'/api/datasets/{did}',headers=h).status_code==404
        assert c.get('/api/runs/guest-run',headers=h).status_code==404
        assert c.post('/api/runs',headers=h,json={'dataset_id':did}).status_code==400
    for h in [h1]:
        assert c.get(f'/api/datasets/{did}',headers=h).status_code==200
        assert c.get('/api/runs/guest-run',headers=h).status_code==200
    assert c.post('/api/auth/login',json={'email':'sin@example.test','password':'correct-password','guest_id':'guest_session_123'}).json()['claimed_items']==0


def test_login_also_adopts_current_guest_records(api):
    c,d=api
    account=register(c).json()
    guest={'X-Guest-Id':'new_guest_session_123'}
    up=upload(c,guest); assert up.status_code==200
    login=c.post('/api/auth/login',headers=guest,json={'email':'sin@example.test','password':'correct-password','guest_id':'new_guest_session_123'})
    assert login.status_code==200
    assert login.json()['claimed_items']==1
    assert d.datasets.find_one({'dataset_id':up.json()['dataset_id']})['owner']=='user:'+account['user']['user_id']


@pytest.mark.parametrize('token',['garbage','x.y','a.!','Bearer ','.','null'])
def test_invalid_bearer_is_unauthenticated_not_server_error(api,token):
    c,d=api
    r=c.get('/api/auth/me',headers={'Authorization':'Bearer '+token})
    assert r.status_code==200, r.text
    assert r.json()['authenticated'] is False


@pytest.mark.parametrize('filename,data',[
    ('empty.csv',b''),('single.csv',b'only\n1\n'),('headers.csv',b'a,b\n'),
    ('bad.txt',b'a,b\n1,2\n'),('broken.xlsx',b'not-an-excel-file'),
    ('infinite.csv',b'feature,outcome\n1,0\ninf,1\n3,0\n'),
])
def test_invalid_dataset_upload_is_client_error(api,filename,data):
    c,d=api
    r=c.post('/api/datasets/upload',files={'file':(filename,data,'application/octet-stream')})
    assert 400<=r.status_code<500,r.text
    assert d.datasets.count_documents({})==0


def test_xlsx_upload_and_missing_target(api):
    import pandas as pd
    c,d=api
    data=io.BytesIO(); pd.DataFrame({'age':[21,22,23],'outcome':[0,1,0]}).to_excel(data,index=False)
    r=c.post('/api/datasets/upload',files={'file':('sample.xlsx',data.getvalue(),'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')})
    assert r.status_code==200,r.text
    did=r.json()['dataset_id']
    invalid=c.post(f'/api/datasets/{did}/target',json={'target_column':'not_present'})
    assert invalid.status_code==200
    assert invalid.json()['target']['status']=='invalid'
    assert c.post(f'/api/datasets/{did}/target',json={'target_column':''}).status_code==400


@pytest.mark.parametrize('payload',[
    {}, {'dataset_id':'missing'}, {'dataset_id':[]},
    {'dataset_id':'sample','options':['bad']}, {'dataset_id':'sample','mode':[]},
])
def test_malformed_run_input_is_client_error(api,payload):
    c,d=api
    d.datasets.insert_one({'dataset_id':'sample','owner':None})
    r=c.post('/api/runs',json=payload)
    assert 400<=r.status_code<500,r.text


def test_cors_preflight_and_disallowed_origin(api):
    c,d=api
    r=c.options('/api/runs',headers={'Origin':'http://localhost:5173','Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'authorization,content-type'})
    assert r.status_code==200
    assert r.headers['access-control-allow-origin']=='http://localhost:5173'
    r=c.options('/api/runs',headers={'Origin':'https://unrelated.example','Access-Control-Request-Method':'POST'})
    assert r.status_code==400
    assert 'access-control-allow-origin' not in r.headers


def test_worker_failure_is_recorded_and_existing_runs_remain(api,monkeypatch):
    c,d=api
    d.datasets.insert_one({'dataset_id':'sample','owner':None})
    d.automl_runs.insert_one({'run_id':'historical','status':'completed','owner':None})
    run=c.post('/api/runs',json={'dataset_id':'sample'}).json()['run']
    def failure(*a,**kw): raise ValueError('EXPECTED_INVALID_DATASET')
    monkeypatch.setattr(run_service,'run_preprocessing',failure)
    run_service._execute(run['run_id'],'sample','automatic',{})
    doc=d.automl_runs.find_one({'run_id':run['run_id']})
    assert doc['status']=='failed'
    assert doc['failed_stage']=='M3'
    assert doc['stages']['M3']['status']=='failed'
    assert 'EXPECTED_INVALID_DATASET' in doc['error']
    assert d.automl_runs.find_one({'run_id':'historical'})['status']=='completed'


def test_oversize_upload_is_rejected_without_creating_record(api,monkeypatch):
    c,d=api
    monkeypatch.setattr(dataset_service,'MAX_FILE_SIZE_BYTES',4)
    r=upload(c,{'X-Guest-Id':'oversize_guest_123'})
    assert r.status_code==400,r.text
    assert d.datasets.count_documents({})==0
