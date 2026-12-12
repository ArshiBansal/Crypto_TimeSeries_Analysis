# ───────────────────────────────────────────────────────────
# Bitcoin Market Microstructure & Predictive Intelligence
# Quick-start commands
# ───────────────────────────────────────────────────────────

# 1. Install dependencies
install:
	python -m pip install -r requirements.txt

# 1b. Install research dependencies (notebooks + Spark + models)
install-research:
	python -m pip install -r requirements-research.txt

# 2. Run the default 50,000-row sample through all 4 notebooks.
#    Spark uses JAVA_HOME when set; see configs/.env.example.
run:
	@python scripts/prepare_data.py

# 2b. Run all available source rows through the notebooks.
run-full:
	python scripts/prepare_data.py --full

# 2c. Override the sample size.
run-audit:
	python scripts/prepare_data.py --sample-rows 10000

# 3. Launch Streamlit dashboard
app:
	python -m streamlit run Home.py

# 4. Open notebooks interactively
nb:
	jupyter notebook notebooks/

# 5. Run tests
test:
	python -m pytest -q

# 6. Clean generated outputs (keeps src/ and notebooks/)
clean:
	@if exist "processed" rmdir /s /q processed
	@if exist "artifacts" rmdir /s /q artifacts
	@if exist "reports" rmdir /s /q reports
	@echo "Cleaned generated directories."

# 7. Check Java version (precondition for Spark)
check-java:
	@java -version 2>&1 || echo "Java not found. Install Java 17 or 21."