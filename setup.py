from pathlib import Path
required = ['app/main.py', 'app/templates/index.html', 'Dockerfile', 'railway.json', 'requirements.txt', 'README.md']
missing = [p for p in required if not (Path(__file__).parent / p).is_file()]
if missing:
    raise SystemExit('Missing files: ' + ', '.join(missing))
print('VANTA project files look complete.')
