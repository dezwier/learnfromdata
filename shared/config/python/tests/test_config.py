import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from lfd_config import Config, ConfigError, Setting, min_app_version


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make(settings=None, clock=None, engine=None):
    engine = engine or create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    config = Config(engine, settings or [
        Setting("daily_limit", "Daily limit", "int", default=5, group="Quotas", min=0, max=100),
        Setting("ratio", "Ratio", "float", default=lambda: 0.5),
        Setting("open", "Open", "bool", default=True),
        Setting("flows", "Flows", "json", default={"new": []}),
        Setting("jobs", "Jobs", "json", default={}, hidden=True),
        min_app_version(),
    ], clock=clock or Clock())
    config.create()
    return config


def test_defaults_then_overrides_then_reset():
    config = make()
    assert config.get("daily_limit") == 5 and config.get("ratio") == 0.5 and config.get("min_app_version") == ""
    config.update({"daily_limit": "7", "open": "false", "flows": {"new": [1]}}, by="admin@x.org")
    assert config.get("daily_limit") == 7 and config.get("open") is False and config.get("flows") == {"new": [1]}
    config.update({"daily_limit": None})
    assert config.get("daily_limit") == 5


def test_bad_values_change_nothing():
    config = make()
    for updates in ({"daily_limit": 101}, {"daily_limit": 2.5}, {"open": "maybe"},
                    {"min_app_version": "1.4"}, {"nope": 1}, {"ratio": 1, "daily_limit": -1}):
        with pytest.raises(ConfigError):
            config.update(updates)
    assert config.get("ratio") == 0.5 and config.history() == []
    config.update({"min_app_version": "1.4.0"})
    assert config.get("min_app_version") == "1.4.0"


def test_the_apps_own_validation():
    def even(value):
        if value % 2:
            raise ValueError("must be even")
        return value

    config = make([Setting("n", "N", "int", default=2, validate=even)])
    with pytest.raises(ConfigError, match="N: must be even"):
        config.update({"n": 3})
    config.update({"n": 4})


def test_other_processes_see_a_change_within_refresh_seconds():
    clock = Clock()
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    api, worker = make(clock=clock, engine=engine), make(clock=clock, engine=engine)
    assert worker.get("daily_limit") == 5
    api.update({"daily_limit": 9})
    assert api.get("daily_limit") == 9  # the process that saved it: at once
    assert worker.get("daily_limit") == 5  # the others: from their snapshot …
    clock.now += 61
    assert worker.get("daily_limit") == 9  # … until it is a minute old


def test_admin_items_and_history():
    config = make([Setting("langs", "Languages", "json", default=None,
                           display=lambda v: v if v is not None else ["all"]),
                   Setting("jobs", "Jobs", "json", default={}, hidden=True)])
    items = config.items()
    assert [i["key"] for i in items] == ["langs"]
    assert items[0]["value"] == ["all"] and items[0]["custom"] is False
    config.update({"langs": ["nl"]}, by="a@x.org")
    config.update({"langs": None}, by="b@x.org")
    config.update({"langs": None}, by="c@x.org")  # nothing to reset: no history row
    assert [(h["value"], h["changed_by"]) for h in config.history()] == [(None, "b@x.org"), (["nl"], "a@x.org")]
    config.update({"langs": ["fr"]}, by="a@x.org")
    item = config.items()[0]
    assert item["custom"] and item["value"] == ["fr"] and item["updated_by"] == "a@x.org" and item["updated_at"]
    assert len(config.items(include_hidden=True)) == 2


def test_two_settings_with_one_key_are_refused():
    with pytest.raises(ValueError):
        Config(create_engine("sqlite://"), [Setting("a", "A", "int"), Setting("a", "B", "int")])


def test_defaults_until_the_tables_exist():
    config = Config(create_engine("sqlite://"), [Setting("n", "N", "int", default=3)])
    assert config.get("n") == 3  # no table: defaults, not an error
    config.create()
    config.update({"n": 4})
    assert config.get("n") == 4
