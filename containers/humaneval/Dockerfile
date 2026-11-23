ARG BASE_IMAGE
FROM ${BASE_IMAGE}
WORKDIR /tmp
COPY worker.py bounded_process.py /opt/evaluator/
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 10001:10001
ENTRYPOINT ["python", "-I", "/opt/evaluator/worker.py"]
