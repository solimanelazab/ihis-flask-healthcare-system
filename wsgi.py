from app import create_app
from app.deployment import prepare_render_database


app = create_app()
prepare_render_database(app)


if __name__ == "__main__":
    app.run()
