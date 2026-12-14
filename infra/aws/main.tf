# Durable infrastructure for pipeline runs: the instance role, scoped to one prefix of an
# existing bucket, and a launch template whose user data runs one run spec. Code, inputs and
# results live under s3://<bucket>/<s3_prefix>/{code,inputs,runs}. Runs are started with
# scripts/aws_runs.py launch, which calls ec2 run-instances on this template; each instance
# terminates itself when its run ends, so Terraform does not track instances.

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = var.project }
  }

  # aws-emulator for local tests (infra/aws/test/); null for the real account
  dynamic "endpoints" {
    for_each = var.endpoint == null ? [] : [var.endpoint]
    content {
      ec2 = endpoints.value
      iam = endpoints.value
      s3  = endpoints.value
      ssm = endpoints.value
      sts = endpoints.value
    }
  }
  s3_use_path_style           = var.endpoint != null
  skip_credentials_validation = var.endpoint != null
}

locals {
  s3_base = "s3://${var.bucket_name}/${var.s3_prefix}"
  ami_id  = var.ami_id != null ? var.ami_id : data.aws_ssm_parameter.ubuntu[0].value
}

# ---- results bucket: existing, not managed here -------------------------
data "aws_s3_bucket" "results" {
  bucket = var.bucket_name
}

# ---- instance role: read/write the bucket, SSM shell for debugging --------
resource "aws_iam_role" "runner" {
  name = "${var.project}-runner"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "bucket" {
  name = "bucket"
  role = aws_iam_role.runner.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect    = "Allow"
        Action    = ["s3:ListBucket"]
        Resource  = data.aws_s3_bucket.results.arn
        Condition = { StringLike = { "s3:prefix" = ["${var.s3_prefix}/*"] } }
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
        Resource = "${data.aws_s3_bucket.results.arn}/${var.s3_prefix}/*"
      },
    ]
  })
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.runner.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "runner" {
  name = "${var.project}-runner"
  role = aws_iam_role.runner.name
}

# ---- network: default VPC, outbound only (no SSH; use SSM) ----------------
data "aws_vpc" "default" {
  default = true
}

resource "aws_security_group" "runner" {
  name        = "${var.project}-runner"
  description = "Pipeline runners, outbound only"
  vpc_id      = data.aws_vpc.default.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# ---- launch template --------------------------------------------------------
data "aws_ssm_parameter" "ubuntu" {
  count = var.ami_id == null ? 1 : 0
  name  = var.ami_ssm_parameter
}

resource "aws_launch_template" "runner" {
  name_prefix                          = "${var.project}-runner-"
  image_id                             = local.ami_id
  instance_type                        = var.default_instance_type
  instance_initiated_shutdown_behavior = "terminate"
  vpc_security_group_ids               = [aws_security_group.runner.id]
  update_default_version               = true

  iam_instance_profile {
    arn = aws_iam_instance_profile.runner.arn
  }

  # IMDSv2 only; instance tags readable from the metadata service (the user data reads its run from them)
  metadata_options {
    http_endpoint          = "enabled"
    http_tokens            = "required"
    instance_metadata_tags = "enabled"
  }

  block_device_mappings {
    device_name = "/dev/sda1"
    ebs {
      volume_size           = var.default_volume_gb
      volume_type           = "gp3"
      delete_on_termination = true
    }
  }

  user_data = base64encode(templatefile("${path.module}/user_data.sh.tftpl", {
    s3_base        = local.s3_base
    install_system = file("${path.module}/install_system.sh")
  }))

  tag_specifications {
    resource_type = "instance"
    tags          = { Project = var.project }
  }
  tag_specifications {
    resource_type = "volume"
    tags          = { Project = var.project }
  }
}
