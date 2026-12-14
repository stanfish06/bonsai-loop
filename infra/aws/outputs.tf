output "s3_base" {
  description = "s3://<bucket>/<prefix>; code/, inputs/ and runs/ live under it"
  value       = local.s3_base
}

output "launch_template_id" {
  value = aws_launch_template.runner.id
}

output "region" {
  value = var.region
}
