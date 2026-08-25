# Engineering Handbook

This handbook covers how the platform team ships and operates software.

## Deployment

We deploy to EC2 using GitHub Actions. Every merge to `main` builds a container
image, pushes it to GHCR, and triggers a rolling release. A deploy takes about
eleven minutes end to end.

## Rollback

To roll back a bad release, run `make rollback`. It repoints the running service at
the previous image tag. Rollback takes under two minutes and does not require a
rebuild. The on-call engineer owns the decision to roll back.

## On-call

On-call rotates weekly. The primary responder must acknowledge a page within five
minutes. Escalation goes to the secondary after fifteen minutes without
acknowledgement.

## Incident severity

Severity 1 means total outage or data loss. Severity 2 means a major feature is
unavailable. Severity 3 means degraded performance with a workaround available.
Only Severity 1 incidents require a public status page update.

# Security

## Access reviews

Production access is reviewed quarterly. Any account inactive for sixty days is
automatically disabled.

## Secrets

Secrets live in AWS Secrets Manager. Committing a secret to git requires immediate
rotation and an incident report, regardless of whether the repository is private.
