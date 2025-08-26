from dataclasses import dataclass

@dataclass
class User:
    user_id: int
    name: str
    age: int

@dataclass
class Item:
    item_id: int
    title: str
    category: str