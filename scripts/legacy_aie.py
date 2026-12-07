"""Port the pinned Qwen attention DMA descriptors to the installed IRON API."""

from aie.dialects import aie
from aie.extras import types
from aie.extras.meta import region_op


def dma_bd(buffer, *, offset=None, len=None, dimensions=None):
    sizes, strides = zip(*dimensions) if dimensions else (None, None)
    return aie.dma_bd(buffer, sizes=sizes, strides=strides, offset=offset, transfer_len=len)


def packetflow(*, pkt_id, source, source_port, source_channel, dest, dest_port, dest_channel,
               keep_pkt_header=False):
    dests = {"dest": dest, "port": dest_port, "channel": dest_channel}
    return aie.packetflow(pkt_id, source, source_port, source_channel, dests,
                          keep_pkt_header=keep_pkt_header)


def _legacy_core(tile, link_with=None, *, stack_size=None):
    """Retain the link object on legacy cores whose object depends on the tile."""
    return aie.CoreOp(result=types.index(), tile=tile, stack_size=stack_size, link_with=link_with)


legacy_core = region_op(_legacy_core, terminator=lambda *_: aie.EndOp())
