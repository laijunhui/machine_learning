from src.train import train


def test_placeholder_print(capsys):
    # ensure print output is captured and visible to pytest when requested
    print("Placeholder test executed successfully.", flush=True)
    captured = capsys.readouterr()
    assert "Placeholder test executed successfully." in captured.out


def test_train_main_prints_config(capsys):
    # call the train main and assert it prints the config path
    train.main("configs/config.yaml")
    captured = capsys.readouterr()
    assert "Training with config: configs/config.yaml" in captured.out
