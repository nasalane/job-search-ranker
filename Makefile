PY = PYTHONPATH=src python3

.PHONY: install data train eval test api ui all clean

install:
	python3 -m pip install -r requirements.txt
	# macOS only: LightGBM needs OpenMP -> `brew install libomp`

data:        ## download dataset, build corpus + benchmark
	$(PY) scripts/01_build_data.py

train:       ## index retrievers + train the LambdaMART ranker
	$(PY) scripts/02_train_ranker.py

eval:        ## run full evaluation -> artifacts/report.{json,md}
	$(PY) scripts/03_evaluate.py

test:        ## run unit tests (metrics, relevance)
	$(PY) -m pytest tests/ -q

api:         ## start the FastAPI service on :8000
	$(PY) scripts/04_serve.py

ui:          ## start the Streamlit demo
	PYTHONPATH=src streamlit run src/jobrec/serve/app.py

all: data train eval

clean:
	rm -rf artifacts/* data/processed/* data/raw/*
