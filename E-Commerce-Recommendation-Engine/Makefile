.PHONY: setup train evaluate run app docker test

    setup:
    python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

    train:
    python src/pipelines/train_pipeline.py --epochs 20 --factors 50 --topk 10 --evaluate

    evaluate:
    python src/pipelines/train_pipeline.py --evaluate

    run:
    FLASK_APP=src/app.py flask run --reload --port 8000

    app:
    python src/app.py

    docker:
    docker build -t ecommerce-recsys:latest .

    test:
    pytest -q