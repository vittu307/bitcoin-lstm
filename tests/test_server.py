from server import app


def test_dashboard_routes():
    client = app.test_client()
    index = client.get('/')
    routes = client.get('/manus-routes.json')
    assert index.status_code == 200
    assert b'BTC / LSTM' in index.data
    assert routes.status_code == 200
    assert routes.get_json()['routes'][0]['path'] == '/'
