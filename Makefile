.PHONY: up down train test predict clean

up:
	docker compose up -d --build

down:
	docker compose down

train:
	python -m agents.supervisor

ui:
	streamlit run frontend/app.py

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1

clean:
	rm -rf __pycache__ .pytest_cache model_cards/*.md monitoring/production_data.csv