def test_sample():
    assert True


def test_config_import():
    from backend.app.core.config import Settings

    s = Settings()
    assert s.embedding_dimension == 384
    assert s.embedding_model_name == "all-MiniLM-L6-v2"
