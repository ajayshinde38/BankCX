pipeline {
  agent any
  environment { OMP_NUM_THREADS = '1'; OPENBLAS_NUM_THREADS = '1' }
  stages {
    stage('Install') { steps { sh 'python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest ruff' } }
    stage('Verify') { steps { sh '.venv/bin/ruff check . && .venv/bin/python -m compileall -q *.py && node --check public/app.js && node --check public/analytics.js && .venv/bin/python -m pytest -q && node verify.cjs' } }
    stage('Build') { steps { sh 'docker compose config -q && docker build -t bankcx:test .' } }
  }
}
