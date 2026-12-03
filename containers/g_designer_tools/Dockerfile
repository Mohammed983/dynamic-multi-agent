ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG SOURCE_SHA256
LABEL org.dynamic-multi-agent.g_designer_tools=${SOURCE_SHA256}
COPY src/bounded_process.py /opt/g_designer/bounded_process.py
COPY containers/g_designer_tools/worker.py /opt/g_designer/worker.py
ENV PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
WORKDIR /tmp
ENTRYPOINT ["python", "-I", "/opt/g_designer/worker.py"]
