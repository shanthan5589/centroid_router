# Weekly model health checks on Cloud Run

The web service never sends health-check inference requests. A Cloud Run Job
checks each configured model/provider target once a week and writes one aggregate
status per model to Neon PostgreSQL. The docs page reads the saved status; it
does not trigger probes.

## 1. Configure Neon and Cloud Run environment variables

Create a Neon PostgreSQL database and use its pooled connection string as the
`DATABASE_URL` environment variable. Keep the connection string out of source
control and chat.

In the Cloud Run service's **Variables & Secrets** settings, add `DATABASE_URL`
with the Neon connection string as its value. The code reads it from the
environment; it does not require Secret Manager.

The health-check job needs its own environment variables; it does not inherit
the web service's variables. Add `DATABASE_URL` and the provider API keys used by
the service to the job, using the same variable names. Plain environment values
are visible to principals with permission to inspect the Cloud Run configuration;
Secret Manager can be used instead if you prefer that access boundary.

## 2. Create and initialize the health-check job

In Cloud Run, open **Jobs → Create Job**. Use the same container image as the
service, set the container command to `python` and the arguments to
`-m centroid_router.model_health_job`, and add the environment variables
described above. Set a 10-minute task timeout and one retry.

Run the job once from the Cloud Run Jobs page. This creates the PostgreSQL table
and populates the initial statuses.

## 3. Schedule it weekly

In Cloud Scheduler, create a weekly HTTP job that calls the Cloud Run Jobs API
`run` method for `centroid-router-health-check` in `us-central1`. Use POST with
OAuth authentication from a service account that has permission to invoke the
Cloud Run Job. For example, schedule it for Monday at 09:00 UTC.

Cloud Build updates the job image on subsequent deployments once the job exists.
The app reads persisted statuses from PostgreSQL; it makes no provider calls on
service startup, cold start, or page visits.
