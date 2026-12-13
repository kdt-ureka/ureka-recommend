#!/bin/sh
set -eu

test -f pyproject.toml

# Resolve on the same Linux/Python minor version used by the application image.
python -m piptools compile --generate-hashes --output-file=requirements.txt pyproject.toml
python -m piptools compile --generate-hashes --extra=dev --constraint=requirements.txt --output-file=requirements-dev.txt pyproject.toml
# 평가 전용(ragas). dev와 함께 설치할 수 있게 dev 고정 파일에 맞춘다. 서버 이미지와 CI는 설치하지 않는다.
python -m piptools compile --generate-hashes --extra=ragas --constraint=requirements-dev.txt --output-file=requirements-ragas.txt pyproject.toml

echo "Dependency files prepared. Review the diff, then run lint, formatting checks and tests."
