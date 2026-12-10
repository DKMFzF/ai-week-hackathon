"""Проверки локального хранилища: общий индекс между экземплярами API."""

from pathlib import Path

from app.storage import LocalStore


def _create_object(store: LocalStore, name: str) -> dict:
    return store.create_object(
        name=name,
        n_resonators=12,
        f0_hz=12.73e9,
        bw_hz=41e6,
        topology=[[index, index + 1] for index in range(1, 12)],
    )


def test_second_instance_sees_new_object(tmp_path: Path) -> None:
    """Сервер, стартовавший раньше, видит объекты другого экземпляра."""
    first = LocalStore(tmp_path)
    second = LocalStore(tmp_path)
    assert second.list_objects() == []

    created = _create_object(first, "объект из первого процесса")

    assert second.get_object(created["id"]) is not None
    assert [item["id"] for item in second.list_objects()] == [created["id"]]


def test_writes_do_not_drop_entries_of_another_instance(tmp_path: Path) -> None:
    """Перед записью индекс перечитывается, поэтому чужие события не теряются."""
    first = LocalStore(tmp_path)
    second = LocalStore(tmp_path)
    record = _create_object(first, "объект")

    second.add_journal_entry(
        kind="object.created", title="событие второго процесса", object_id=record["id"]
    )
    first.add_journal_entry(
        kind="object.created", title="событие первого процесса", object_id=record["id"]
    )

    titles = [entry["title"] for entry in first.list_journal()]
    assert titles == ["событие первого процесса", "событие второго процесса"]
