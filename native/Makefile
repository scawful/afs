CC ?= cc
CFLAGS ?= -O2
WARNFLAGS := -std=c99 -Wall -Wextra -Werror -pedantic
CPPFLAGS ?=
LDFLAGS ?=

PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin
INSTALL ?= install

TARGET := afs-fast
SRCS := afs_fast.c afs_fast_io.c afs_fast_json.c
HDRS := afs_fast.h

.PHONY: all clean install uninstall strip

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CC) $(WARNFLAGS) $(CFLAGS) $(CPPFLAGS) -o $(TARGET) $(SRCS) $(LDFLAGS)

strip: $(TARGET)
	strip $(TARGET)

install: $(TARGET)
	$(INSTALL) -d "$(DESTDIR)$(BINDIR)"
	$(INSTALL) -m 0755 $(TARGET) "$(DESTDIR)$(BINDIR)/$(TARGET)"

uninstall:
	rm -f "$(DESTDIR)$(BINDIR)/$(TARGET)"

clean:
	rm -rf $(TARGET) *.o build
