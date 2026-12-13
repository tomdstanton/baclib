/*******************************************************************************
    PRODIGAL (PROkaryotic DynamIc Programming Genefinding ALgorithm)
    Copyright (C) 2007-2016 University of Tennessee / UT-Battelle

    Code Author:  Doug Hyatt

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.
*******************************************************************************/

#ifndef PRODIGAL_BITMAP_H_
#define PRODIGAL_BITMAP_H_

static inline unsigned char test(const unsigned char *bm, int ndx) {
  return (bm[ndx >> 3] & (1u << (ndx & 0x07))) ? 1 : 0;
}

static inline void clear(unsigned char *bm, int ndx) {
  bm[ndx >> 3] &= (unsigned char)~(1u << (ndx & 0x07));
}

static inline void set(unsigned char *bm, int ndx) {
  bm[ndx >> 3] |= (unsigned char)(1u << (ndx & 0x07));
}

static inline void toggle(unsigned char *bm, int ndx) {
  bm[ndx >> 3] ^= (unsigned char)(1u << (ndx & 0x07));
}

#endif
