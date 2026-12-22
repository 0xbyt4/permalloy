"""tools/draft_head.py without a model, numpy or MLX: the pack reader, the hash that ties a head to its pack, the file."""
import hashlib
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import draft_head as d


def gguf(tensors, pairs=b'', count=0, align=32):
    """A GGUF file of `tensors`: (name, dims, type, data)."""
    text = lambda s: struct.pack('<Q', len(s)) + s.encode()
    head = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), count) + pairs
    at, body = 0, b''
    for name, dims, ty, data in tensors:
        head += text(name) + struct.pack(f'<I{len(dims)}Q', len(dims), *dims) + struct.pack('<IQ', ty, at)
        body += data + b'\0' * (-len(data) % align)
        at = len(body)
    return head + b'\0' * (-len(head) % align) + body


class DraftHeadTest(unittest.TestCase):
    def pack(self, tensors, **more):
        f = tempfile.NamedTemporaryFile(suffix='.gguf', delete=False)
        self.addCleanup(os.unlink, f.name)
        with f:
            f.write(gguf(tensors, **more))
        return d.Pack(f.name)

    def tensors(self, last=b'\4\0'):
        big = bytes(range(256)) * 257       # more than the 64 KB that count of an expert tensor
        return [('output.weight', [2], 1, b'\1\0\2\0'), ('blk.4.nextn.eh_proj.weight', [2, 1], 1, b'\3\0' + last),
                ('blk.4.ffn_up_exps.weight', [len(big) // 2], 1, big), ('blk.40.attn_q.weight', [1], 1, b'\5\0')], big

    def test_reads_tensors_past_metadata_of_all_kinds(self):
        text = lambda s: struct.pack('<Q', len(s)) + s.encode()
        pairs = text('general.alignment') + struct.pack('<II', 4, 64) + text('a') + struct.pack('<IIQ', 9, 8, 2) + text('x') + text('yy') + text('b') + struct.pack('<IB', 7, 1)
        p = self.pack(self.tensors()[0], pairs=pairs, count=3, align=64)
        self.assertEqual(p.meta, {'general.alignment': 64, 'a': ['x', 'yy'], 'b': True})
        self.assertEqual(p.raw('output.weight'), b'\1\0\2\0')
        self.assertEqual(p.raw('blk.4.nextn.eh_proj.weight'), b'\3\0\4\0')
        self.assertEqual(p.raw('blk.40.attn_q.weight'), b'\5\0')
        self.assertEqual(p.head_prefix(), 'blk.4.')

    def test_the_shortlist_holds_the_likeliest_ids_with_every_kind_of_text_at_the_same_weight(self):
        long = [([7, 200000], [0.9, 0.1])] * 50 + [([9, d.SPECIAL + 1], [0.5, 0.5])]
        short = [([150000, 9], [0.7, 0.0])]
        self.assertEqual(d.common_ids([long, short], 3), [7, 150000, 200000])
        self.assertEqual(d.common_ids([long, short], 6), [0, 1, 7, 9, 150000, 200000])

    def test_a_file_that_is_no_gguf_is_refused(self):
        with tempfile.NamedTemporaryFile() as f:
            f.write(b'GGML' + bytes(64))
            f.flush()
            self.assertRaises(ValueError, d.Pack, f.name)

    def test_the_hash_covers_the_heads_block_alone_and_64_kb_of_an_expert_tensor(self):
        tensors, big = self.tensors()
        want = hashlib.sha256(b'nextn.eh_proj.weight' + struct.pack('<IIQQ', 1, 2, 2, 1) + b'\3\0\4\0'
                              + b'ffn_up_exps.weight' + struct.pack('<IIQ', 1, 1, len(big) // 2) + big[:65536]).digest()
        self.assertEqual(self.pack(tensors).fingerprint(), want)
        self.assertNotEqual(self.pack(self.tensors(b'\6\0')[0]).fingerprint(), want)

    def test_the_files_layout(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'a.head')
            d.write_head(path, bytes(range(32)), [('n.weight', 1, 2, b'abcd')])
            with open(path, 'rb') as f:
                self.assertEqual(f.read(), b'HPT2' + bytes(range(32)) + struct.pack('<II', 1, 8) + b'n.weight' + struct.pack('<II', 1, 2) + b'abcd')


if __name__ == '__main__':
    unittest.main()
