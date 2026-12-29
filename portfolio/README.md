# Sai Varshini Makam — Portfolio

A static portfolio built with HTML, CSS, and vanilla JavaScript. It has no
build step, paid dependencies, profile photograph, or external font requests.

## Preview locally

From the repository root, run:

```powershell
python -m http.server 8000 --directory portfolio
```

Then open `http://localhost:8000`. The contact form opens the visitor's
configured email application; it does not submit data to a server.

## GitHub Pages

The repository workflow at `.github/workflows/deploy-portfolio.yml` publishes
the `portfolio/` directory when changes are pushed to `main`. In the GitHub
repository settings, set **Pages → Build and deployment → Source** to
**GitHub Actions**. The workflow can also be started with `workflow_dispatch`.

The resume button links to the supplied Google Drive file. The file currently
requires Google sign-in; make its sharing permission available to intended
viewers for public downloads to work.

## Content accuracy

The project summary and reported test metrics are based on the linked citation
intent repository and its checked-in result CSV. The arrhythmia and certificate
generator descriptions and technology stacks are based on their linked public
GitHub repositories. The SQLi description and stack are based on its public
README and source code. The arrhythmia project is explicitly identified as
educational research, not a clinical diagnostic system. No publication,
employment, training, or certification claims have been added without verified
information.
