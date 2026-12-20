# AI-assisted (Claude); reviewed by Amitaash-Rao-R.
FROM p4lang/p4c:latest
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      mininet iproute2 iputils-ping net-tools tcpdump tcpreplay bridge-utils python3-scapy python3-venv python3-pip \
    && rm -rf /var/lib/apt/lists/*
COPY p4_switch/requirements.txt /tmp/requirements.txt
RUN /usr/bin/python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install -r /tmp/requirements.txt scikit-learn pandas
ENV PATH=/opt/venv/bin:$PATH
