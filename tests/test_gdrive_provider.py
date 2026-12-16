import os
import tempfile

from data_persistence.gdrive_sync import GDrivePersistenceSync, LocalPersistenceService


def test_honest_naming_and_local_provider_fallback():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "local_state.db")
        service = LocalPersistenceService(db_path=db_path)

        assert GDrivePersistenceSync is LocalPersistenceService

        service.save_state("test_key", {"status": "ok", "value": 123})
        val = service.get_state("test_key")
        assert val["status"] == "ok"
        assert val["value"] == 123

        res = service.sync_to_gdrive()
        assert res["status"] == "SUCCESS"
        assert res["mode"] == "LOCAL_PERSISTENCE"
        assert os.path.exists(res["snapshot"])
