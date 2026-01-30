import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.simulink import SimulinkDataset
from src.types import TensorData


def test_simulink_dataset():
    data_path = "data/data.npz"

    dataset = SimulinkDataset(
        path=str(data_path),
        channel_var="Target_H_Set",
        weights_var="Target_W_MU_Set",
    )

    channel_td = dataset.get("channel")
    weights_td = dataset.get("weights")

    assert isinstance(channel_td, TensorData)
    assert isinstance(weights_td, TensorData)
