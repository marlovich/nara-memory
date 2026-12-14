"""Nó online (cadeira real ou simulação em tempo real): instrução em texto -> memória -> ancoragem -> NavigateToPose.

Mesma lógica da condição C6 do piloto (decide_w1.py), com os modelos atrás de servidores compatíveis com a API da
OpenAI (vLLM na Jetson ou numa estação): /v1/chat/completions para o LLM e o Molmo3, /v1/embeddings para o
Qwen3-VL-Embedding. Sem servidor configurado, o nó sobe mas recusa as metas.

Tópicos: entrada /nara_memory/instruction (std_msgs/String); saída /nara_memory/evidence (std_msgs/String, JSON com
o quadro usado como evidência, para a IHM mostrar antes de partir). A ação FindAndGo própria fica para quando a
interface for aprovada pelo grupo; até lá o nó usa o tópico, mais simples de integrar ao noblerobotics_hmi.
"""
import json, os
import numpy as np, rclpy, yaml
from rclpy.node import Node
from std_msgs.msg import String
from .store import MemoryStore
from .rooms import Rooms
from .schema import guard2, repair
from .temporal import days_filter, vote_location


class FindAndGo(Node):
    def __init__(self):
        super().__init__('find_and_go')
        p = lambda n, d: self.declare_parameter(n, d).value
        self.mem = MemoryStore(os.path.expanduser(p('memory', '~/nara_memory/merged')), p('embedding', 'qwen3vl'))
        self.rooms = Rooms.load(os.path.expanduser(p('rooms', '~/nara_memory/rooms.yaml')))
        self.llm_url, self.emb_url, self.vlm_url = p('llm_url', ''), p('emb_url', ''), p('vlm_url', '')
        self.today = int(p('today', max(it.get('day', 1) for it in self.mem.items)))
        self.k = int(p('top_k', 10))
        self.ev = self.create_publisher(String, '/nara_memory/evidence', 5)
        self.create_subscription(String, '/nara_memory/instruction', self.on_instruction, 5)
        from nav2_simple_commander.robot_navigator import BasicNavigator
        self.nav = BasicNavigator()
        self.get_logger().info(f'memória com {len(self.mem)} quadros; hoje = dia {self.today}')

    def _post(self, url, body):
        import urllib.request
        req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        return json.loads(urllib.request.urlopen(req, timeout=60).read())

    def interpret(self, text):
        sys = ('Reply only with JSON {"target": ..., "room": <one of ROOMS or null>, "time": {"kind": "now|yesterday|days_ago|usual", "k": int}}. '
               'ROOMS: ' + ', '.join(self.rooms.names()))
        r = self._post(self.llm_url, dict(messages=[dict(role='system', content=sys), dict(role='user', content=text)], temperature=0))
        d, err, _ = guard2(text, repair(r['choices'][0]['message']['content']), self.rooms.names())   # cômodo e tempo pelo texto
        return d, err

    def embed(self, text):
        r = self._post(self.emb_url, dict(input=[f'a photo of a {text}']))
        return np.array(r['data'][0]['embedding'], np.float32)

    def on_instruction(self, msg):
        if not (self.llm_url and self.emb_url and self.vlm_url):
            self.get_logger().error('servidores de modelo não configurados; meta recusada'); return
        d, err = self.interpret(msg.data)
        if err:
            self.get_logger().warn(f'instrução não interpretada ({err}): {msg.data}'); return
        days = days_filter(d['time'], self.today); q = self.embed(d['target'])
        hits = self.mem.search(q, k=self.k, days=days or None, room=d['room'])
        if not hits:
            self.get_logger().warn('nada na memória para essa instrução'); return
        i = hits[0][0]; it = self.mem.items[i]
        # ancoragem com Molmo3 e pose de aproximação: mesma rotina de decide_w1.py, a ligar ao servidor do Molmo3
        self.ev.publish(String(data=json.dumps(dict(frame=it['id'], day=it['day'], room=it['room'], pose=it['pose'], target=d['target']))))
        self.get_logger().info(f"evidência: quadro {it['id']} (dia {it['day']}, {it['room']})")


def main():
    rclpy.init(); n = FindAndGo()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
