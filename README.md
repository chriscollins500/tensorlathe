# GitHub Pages project template

Start a project with the same GitHub Free workflow used by the portfolio projects. The starter includes a static website, Linux and Windows PR checks, dependency review, CodeQL for JavaScript, TypeScript, and Actions, Dependabot, issue forms, and a Pages build that verifies the bytes GitHub actually serves.

## Start a project

- **On GitHub:** choose **Use this template → Create a new repository**. Choose your account, a project name, and **Public** when the repository is ready to appear in the portfolio.
- **From the local template:** run `node scripts/new-project.mjs OWNER/REPO "path-to-new-folder" "Project title" "A short project description"`. Create the GitHub repository from that new folder when the project is ready.

Set the title and description in `project.json`, add your project content to `site/`, and replace this README with the project’s own documentation as it grows. GitHub supplies the repository name in Actions. For a locally checked-out GitHub-generated project, set `repository` in `project.json` or pass `PROJECT_REPOSITORY=OWNER/REPO` in the environment. GitHub-generated projects can leave the field as `null` while using Actions.

## Run the local checks

Node.js 24 or newer is sufficient for the starter. The default project checks need only Node’s standard library.

~~~
npm test
npm run site:build
npm run site:preview
~~~

Open the loopback URL printed by the preview. In a separate terminal, run `npm run site:verify -- --url=http://127.0.0.1:PORT/REPO/` using that exact URL. Each build writes to a fresh directory, so use `npm run site:build -- --out=dist-second` for a second build and pass the same `--out` to preview or verify. The build never replaces a populated folder.

A new site page belongs under `site/`. A directory with `index.html` becomes a route with a trailing slash. Use relative quoted links for local files, or the `{{prefix}}` field for paths that must also work in a nested 404. The other available HTML fields are `{{title}}`, `{{description}}`, `{{repository}}`, `{{repoUrl}}`, and `{{siteUrl}}`. Add the package-manager install and project-specific test steps to `.github/workflows/checks.yml` and `pages.yml` if your project starts using dependencies.

## Enable Pages and protect the default branch

1. On the new public repository, open **Settings → Pages** and set **Source** to **GitHub Actions**. Select **Run workflow** in **Actions → Publish project website** for the first publication if the first push happened before Pages was enabled. Subsequent pushes to the default branch publish the site.
2. Open a normal pull request and confirm the two **Verify** jobs, **Review dependencies**, and both **CodeQL** jobs appear and pass. The supplied CodeQL workflow is the repository’s advanced setup. Use it as the source of CodeQL results.
3. In **Settings → Rules → Rulesets**, import `.github/rulesets/default-branch.json`. The import starts disabled. Confirm the five Actions check names and their provider from the actual PR, then activate **Protect default branch**. It requires pull requests, resolved conversations, passing checks and CodeQL, and blocks deletion and force-pushes. The proposed policy supports a solo maintainer.
4. In the repository’s **Security and quality** settings, check that the dependency graph, Dependabot alerts and security updates, secret scanning with push protection, and private vulnerability reporting are enabled where available on the public plan.

Repository settings are set once per new project. [Creating from a GitHub template](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-repository-from-a-template) · [Pages source setup](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) · [Ruleset import](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/creating-rulesets-for-a-repository) · [Public repository security features](https://docs.github.com/en/code-security/getting-started/github-security-features)

## Join the portfolio

A public, independent repository owned by `chriscollins500` is eligible as soon as GitHub returns it in the owner’s repository list. The active **Publish portfolio** schedule discovers it and publishes the next catalog. A repository made from a GitHub template is independent, so it qualifies when public. Use a meaningful GitHub About description because the new card uses repository metadata. New cards initially link to the repository. The project Pages link is available from the repository’s **Pages** settings and can be set as its GitHub **Homepage**.

The `portfolio` repository name is reserved for the hub’s route namespace. GitHub runs the portfolio schedule asynchronously. Use the workflow’s run history to see when the new card was actually published. [Portfolio](https://chriscollins500.github.io/) · [Native workflow](https://github.com/chriscollins500/chriscollins500.github.io/actions/workflows/portfolio.yml) · [Scheduled Actions behavior](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

## Verification and cost

Standard GitHub-hosted Linux and Windows jobs run for explicitly public repositories. Pull request validation and dependency review use read-only access and write results to the job log. Pages publishes from the default branch, with one Pages artifact that expires after a day. The workflow signs the manifest, deploys that artifact, then independently rebuilds the revision and verifies the attestation, the served files, and the nested 404.

Standard public runners and public Pages are included on GitHub Free. GitHub’s plan and setup documentation was checked on November 28, 2026. [Actions billing](https://docs.github.com/en/actions/concepts/billing-and-usage) · [Artifact attestations](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations)
