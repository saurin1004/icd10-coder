from icd10_coder import train

LOG = """\
Loading pretrained model
Iter 1: Val loss 3.214, Val took 4.1s
Iter 10: Train loss 2.512, Learning Rate 1.000e-04, It/sec 0.812, Tokens/sec 160.2, Trained Tokens 1975, Peak mem 2.731 GB
Iter 20: Train loss 1.104, Learning Rate 1.000e-04, It/sec 0.840, Tokens/sec 165.0, Trained Tokens 3950, Peak mem 2.902 GB
Iter 20: Val loss 0.981, Val took 4.0s
"""


def test_parse_log():
    out = train.parse_log(LOG)
    assert [r["iter"] for r in out["train"]] == [10, 20]
    assert out["train"][1]["loss"] == 1.104
    assert out["train"][1]["peak_mem_gb"] == 2.902
    assert out["train"][0]["it_per_s"] == 0.812
    assert out["val"] == [{"iter": 1, "loss": 3.214}, {"iter": 20, "loss": 0.981}]
