from dataclasses import dataclass

@dataclass
class RecsysConfig:
    data_users: str = "data/users.csv"
    data_items: str = "data/items.csv"
    data_interactions: str = "data/interactions.csv"
    artifacts_dir: str = "src/artifacts"
    model_file: str = "src/artifacts/model_mf.npz"
    user_map: str = "src/artifacts/user_mapping.json"
    item_map: str = "src/artifacts/item_mapping.json"
    item_catalog: str = "src/artifacts/item_catalog.csv"
    random_state: int = 42