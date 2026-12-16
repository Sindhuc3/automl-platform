from unittest.mock import Mock

import pytest

from app.auth.context import current_owner
from app.services import run_service
from app import config


def test_env_file_is_in_backend_directory():
    assert config.ENV_FILE == config.Path(config.__file__).resolve().parent.parent / '.env'


def test_start_run_rejects_another_owners_dataset(monkeypatch):
    datasets = Mock()
    datasets.find_one.return_value = {'dataset_id': 'private', 'owner': 'guest:owner_one'}
    monkeypatch.setattr(run_service, 'datasets_collection', datasets, raising=False)
    runs = Mock()
    monkeypatch.setattr(run_service, 'automl_runs_collection', runs)
    executor = Mock()
    monkeypatch.setattr(run_service, '_EXECUTOR', executor)
    token = current_owner.set('guest:owner_two')
    try:
        with pytest.raises(ValueError, match='DATASET_NOT_FOUND'):
            run_service.start_run('private')
        runs.insert_one.assert_not_called()
        executor.submit.assert_not_called()
    finally:
        current_owner.reset(token)


def test_start_run_rejects_missing_dataset(monkeypatch):
    datasets = Mock()
    datasets.find_one.return_value = None
    monkeypatch.setattr(run_service, 'datasets_collection', datasets, raising=False)
    monkeypatch.setattr(run_service, 'automl_runs_collection', Mock())
    monkeypatch.setattr(run_service, '_EXECUTOR', Mock())
    with pytest.raises(ValueError, match='DATASET_NOT_FOUND'):
        run_service.start_run('missing')
