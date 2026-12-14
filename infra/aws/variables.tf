variable "region" {
  description = "AWS region for the bucket and the runs"
  type        = string
  default     = "us-east-2"
}

variable "project" {
  description = "name prefix and Project tag of every resource"
  type        = string
  default     = "bonsai-loop"
}

variable "bucket_name" {
  description = "existing bucket for code, inputs and results; Terraform does not manage it"
  type        = string
  default     = "stan-sequencing-data"
}

variable "s3_prefix" {
  description = "prefix in the bucket; the instance role can only touch keys under it"
  type        = string
  default     = "processed-active/bonsai-loop"
}

variable "default_instance_type" {
  description = "instance type of the template; scripts/aws_runs.py overrides it per run spec"
  type        = string
  default     = "c7i.8xlarge"
}

variable "default_volume_gb" {
  description = "root volume size of the template; overridden per run spec"
  type        = number
  default     = 100
}

variable "ami_ssm_parameter" {
  description = "SSM parameter with the AMI id: AWS Deep Learning Base AMI (Ubuntu 24.04, NVIDIA driver), for GPU and CPU instances alike"
  type        = string
  default     = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"
}

variable "ami_id" {
  description = "AMI override; default the AMI in ami_ssm_parameter"
  type        = string
  default     = null
}

variable "endpoint" {
  description = "AWS API endpoint override, for tests against aws-emulator"
  type        = string
  default     = null
}
