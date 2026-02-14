import argparse

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('serve')
    args = ap.parse_args()
    if args.cmd == 'serve':
        import uvicorn
        uvicorn.run('services.api.app:app', host='127.0.0.1', port=8092, reload=False)

if __name__ == '__main__':
    main()
