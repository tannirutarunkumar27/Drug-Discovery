import socketio
import asyncio
import random
from rdkit import Chem
from rdkit.Chem import QED, Descriptors

sio = socketio.AsyncServer(
    async_mode='asgi',
    cors_allowed_origins='*'
)

@sio.event
async def connect(sid, environ):
    print(f"Client connected for live inference: {sid}")

@sio.event
async def disconnect(sid):
    print(f"Client disconnected: {sid}")

@sio.event
async def start_generation(sid, data):
    """
    Simulate live molecule generation and stream results to client.
    """
    print(f"Starting live generation for {sid}")
    for i in range(10):
        await asyncio.sleep(1)
        # Mocking a generated SMILES
        smiles = random.choice(["CCO", "CCN", "CCC", "CC(=O)O", "c1ccccc1"])
        mol = Chem.MolFromSmiles(smiles)
        
        if mol:
            qed_val = QED.qed(mol)
            res = {
                "smiles": smiles,
                "qed": round(qed_val, 3),
                "reward": round(random.uniform(0.5, 0.9), 3),
                "step": i
            }
            await sio.emit('molecule_update', res, room=sid)

def get_socket_app(app):
    return socketio.ASGIApp(sio, other_asgi_app=app)
