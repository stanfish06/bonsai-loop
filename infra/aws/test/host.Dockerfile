# Stand-in for the EC2 host: Ubuntu 24.04 (the AMI the launch template uses) with the same
# install_system.sh the user data runs. Build context: infra/aws.
FROM ubuntu:24.04
COPY install_system.sh /root/install_system.sh
RUN bash /root/install_system.sh && rm -rf /var/lib/apt/lists/*
