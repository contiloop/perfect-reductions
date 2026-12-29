def nearest(z, p):
    """Integer nearest-even, including exact values with no discarded bits."""
    bits = max(0, z.bit_length() - p)
    q, r = divmod(z, 1 << bits)
    if 2*r > 1 << bits or (2*r == 1 << bits and q % 2):
        q += 1
    return q << bits
